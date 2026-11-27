"""Comprueba integridad, clasificación y resultados exportados."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


def auditar(folder):
    manifest = json.loads((folder / 'manifiesto.json').read_text(encoding='utf-8'))
    config = manifest['protocolo']
    blocks = len(manifest['perfiles']) * config['realizaciones']
    budget = config['repeticiones']
    if len(manifest['bloques']) != blocks:
        raise ValueError('Número de bloques incorrecto')
    parity = [b['error_paridad'] for b in manifest['bloques'] if b['error_paridad'] is not None]
    if len(parity) != 1 or not 0 <= parity[0] <= 3e-8:
        raise ValueError('Falta la comprobación numérica contra OpenSim')
    for name, entry in manifest['tablas'].items():
        path = folder / name
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        with path.open(encoding='utf-8-sig', newline='') as f:
            rows = sum(1 for _ in csv.DictReader(f))
        if digest != entry['sha256'] or rows != entry['filas']:
            raise ValueError(f'Tabla alterada o incompleta: {name}')
    results = defaultdict(Counter)
    episodes = defaultdict(set)
    bank = {}
    with (folder / 'decisiones.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            mode, policy, profile, seed, index = (row[k] for k in
                ('experimento', 'politica', 'perfil', 'semilla_paciente', 'decision'))
            key = (mode, policy, profile, seed)
            if index in episodes[key]:
                raise ValueError(f'Decisión duplicada: {key} / {index}')
            episodes[key].add(index)
            success = float(row['calidad_ejecucion']) >= config['umbral_calidad']
            level = row['nivel_ejecutado']
            reward = int(level)/80 if success else config['recompensa_fallo']
            if (int(row['exito_ejecucion']) != int(success) or float(row['recompensa_ejecucion']) != reward
                    or len(row['sha256_mot']) != 64 or len(row['sha256_marcadores']) != 64):
                raise ValueError(f'Ejecución incompatible: {key} / {index}')
            estimate = {}
            for candidate in ('40', '60', '80'):
                low, high = (float(row[f'{field}_{candidate}']) for field in ('inferior', 'superior'))
                p = float(row[f'p_{candidate}'])
                trials, hits = (int(row[f'{field}_{candidate}']) for field in ('bloques', 'exitos'))
                if not (trials in (config['bloques_iniciales'], config['bloques_maximos'])
                        and 0 <= low <= high <= 1 and p == hits/trials):
                    raise ValueError(f'Estimación inconsistente: {key} / {index} / {candidate}')
                outcome = ('viable' if low >= config['umbral_viabilidad'] else
                           'inviable' if high < config['umbral_viabilidad'] else 'incierto')
                if outcome != row[f'estado_{candidate}']:
                    raise ValueError(f'Viabilidad inconsistente: {key} / {index} / {candidate}')
                estimate[candidate] = outcome
            max_level = 'sin_opcion'
            for candidate in ('80', '60', '40'):
                outcome = estimate[candidate]
                if outcome == 'inviable':
                    continue
                max_level = candidate if outcome == 'viable' else 'incierto'
                break
            recommendation = row['nivel_recomendado']
            status = (max_level if max_level in ('sin_opcion', 'incierto') else
                      'acierto' if recommendation == max_level else
                      {'viable': 'viable_inferior', 'inviable': 'inviable',
                       'incierto': 'viabilidad_elegida_incierta'}[estimate[recommendation]])
            if row['maximo_viable'] != max_level or row['clasificacion'] != status:
                raise ValueError(f'Máximo viable incorrecto: {key} / {index}')
            if mode == 'banco_comun':
                common = (row['ejercicio'], level, max_level, row['sha256_mot'], row['sha256_marcadores'], *estimate.values())
                if bank.setdefault((profile, seed, index), common) != common:
                    raise ValueError(f'Estado del banco incompatible: {key} / {index}')
            elif level != recommendation:
                raise ValueError(f'La sesión no ejecutó la recomendación: {key} / {index}')
            results[mode, policy][status] += 1
    if (len(episodes) != 10*blocks or len(bank) != blocks*budget
            or any(indices != set(map(str, range(1, budget+1))) for indices in episodes.values())):
        raise ValueError('Presupuesto o emparejamiento incompleto')
    with (folder / 'resumen.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['estrato'] == row['ejercicio'] == 'todos':
                counts = results[row['experimento'], row['politica']]
                n = sum(counts.values())
                evaluated = n-counts['sin_opcion']-counts['incierto']
                if (n != blocks*budget or n != int(row['decisiones']) or evaluated != int(row['evaluables'])
                        or (evaluated and not math.isclose(float(row['acierto_condicional']), counts['acierto']/evaluated))):
                    raise ValueError('El agregado no coincide con las decisiones')
    return {'bloques': blocks, 'decisiones': sum(map(len, episodes.values())),
            'metricas_articulares': manifest['tablas']['metricas_articulares.csv']['filas'],
            'error_maximo_contra_opensim': parity[0]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resultados', type=Path)
    print(json.dumps(auditar(parser.parse_args().resultados)))
