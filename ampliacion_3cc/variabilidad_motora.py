"""Perturbación reproducible de amplitud y ritmo para la ejecución sintética."""
from bisect import bisect_right
from dataclasses import dataclass
import math
from random import Random


def validar_semilla(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError('La semilla del paciente debe ser un entero no negativo')


@dataclass(frozen=True)
class VariabilidadMotora:
    sigma_amplitud_relativa: float
    sigma_fase_relativa: float
    fraccion_varianza_mano: float
    fraccion_varianza_dedo: float

    def __post_init__(self):
        bounds = ((self.sigma_amplitud_relativa, .25), (self.sigma_fase_relativa, .08),
                  (self.fraccion_varianza_mano, 1.), (self.fraccion_varianza_dedo, 1.))
        if any(type(x) not in (int, float) or not 0. <= x <= hi for x, hi in bounds):
            raise ValueError('Dispersión o fracción de varianza fuera de rango')
        if self.fraccion_varianza_mano + self.fraccion_varianza_dedo > 1.:
            raise ValueError('Las fracciones de varianza compartida deben sumar como máximo 1')

    def sorteos(self, seed, decision, limits):
        # El índice de decisión fija el sorteo incluso si cambia la acción o falla una transición.
        rng = Random(f'variabilidad_motora_v1:{seed}:{decision}')
        shared = math.sqrt(self.fraccion_varianza_mano) * rng.gauss(0., 1.)
        digits = sorted({name.split('_', 1)[0] for name in limits})
        per_digit = {digit: math.sqrt(self.fraccion_varianza_dedo) * rng.gauss(0., 1.) for digit in digits}
        joint_weight = math.sqrt(1. - (self.fraccion_varianza_mano + self.fraccion_varianza_dedo))
        latent = {name: shared + per_digit[name.split('_', 1)[0]] + joint_weight * rng.gauss(0., 1.)
                  for name in sorted(limits)}
        phases = {name: self.sigma_fase_relativa * max(-3., min(3., rng.gauss(0., 1.)))
                  for name in ('ida', 'retorno')}
        return latent, phases

    def aplicar(self, seed, decision, names, times, rows, metadata, capacity, limits):
        latent, phases = self.sorteos(seed, decision, limits)
        factors = {}
        for j, name in enumerate(names):
            if not metadata['articulaciones'][name]['activa']:
                continue
            q0 = rows[0][j]
            lo, hi = limits[name]
            requested = 1. + self.sigma_amplitud_relativa * max(-3., min(3., latent[name]))
            # Acota la ganancia de todo el ciclo para evitar mesetas por recorte muestra a muestra.
            above = max(row[j] - q0 for row in rows)
            below = max(q0 - row[j] for row in rows)
            maximum = capacity.get(name, math.inf)
            applied = requested
            if above > 0.:
                applied = min(applied, max(0., hi - q0) / above, maximum / above)
            if below > 0.:
                applied = min(applied, max(0., q0 - lo) / below, maximum / below)
            factors[name] = {'latente_amplitud': latent[name], 'ganancia_solicitada': requested,
                             'ganancia_aplicada': applied, 'rom_base_grados': above + below}

        diagnostics = {'semilla_paciente': seed, 'desplazamiento_fase_fraccion': phases, 'articulaciones': factors}
        if self.sigma_amplitud_relativa == self.sigma_fase_relativa == 0.:
            return rows, diagnostics
        movement = [(p['inicio_s'], p['fin_s'], phases[p['nombre']])
                    for p in metadata['fases'] if p['nombre'] in phases]
        result = []
        for index, t in enumerate(times):
            warped = tiempo_de_ejecucion(t, movement)
            if warped == t:
                row = rows[index]
            else:
                right = bisect_right(times, warped)
                left = right - 1
                ratio = (warped - times[left]) / (times[right] - times[left])
                row = [a + ratio * (b - a) for a, b in zip(rows[left], rows[right])]
            original = rows[index]
            base = rows[0]
            result.append([q0 + factors[name]['ganancia_aplicada'] * (q - q0) if name in factors else unchanged
                           for name, q0, q, unchanged in zip(names, base, row, original)])
        return result, diagnostics


def tiempo_de_ejecucion(t, movement):
    """Deformación monótona anclada a los extremos de cada fase de movimiento."""
    for start, end, shift in movement:
        if start < t < end:
            s = (t - start) / (end - start)
            return t + (end - start) * shift * 16. * s**2 * (1. - s)**2
    return t
