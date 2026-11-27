import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from entorno_3cc import Entorno3CC, STAGE
from variabilidad_motora import VariabilidadMotora, tiempo_de_ejecucion

ACTION = ('posicion_mesa', '80')


class VariabilidadTests(unittest.TestCase):
    def test_deformacion_monotona_con_extremos_fijos(self):
        for shift in (-.24, 0., .24):
            warp = [tiempo_de_ejecucion(i / 100., [(0., 1., shift)]) for i in range(101)]
            self.assertEqual((warp[0], warp[-1]), (0., 1.))
            self.assertTrue(all(a < b for a, b in zip(warp, warp[1:])))

    def test_amplitud_acotada_y_coordenada_inactiva_exacta(self):
        model = VariabilidadMotora(.25, .04, .4, .35)
        names = ['indice_mcp_flexion', 'indice_pip_flexion']
        times = [0., .5, 1., 1.5, 2.]
        rows = [[0., 4.], [10., 4.], [20., 4.], [10., 4.], [0., 4.]]
        meta = {'fases': [{'nombre': 'ida', 'inicio_s': 0., 'fin_s': 1.},
                         {'nombre': 'retorno', 'inicio_s': 1., 'fin_s': 2.}],
                'articulaciones': {names[0]: {'activa': True}, names[1]: {'activa': False}}}
        limits = {names[0]: (-5., 20.), names[1]: (-5., 10.)}
        saturated = False
        for seed in range(48):
            varied, diagnostic = model.aplicar(seed, 1, names, times, rows, meta, {names[0]: 17.}, limits)
            self.assertEqual((varied[0], varied[-1]), (rows[0], rows[-1]))
            self.assertTrue(all(0. <= a <= 17. and b == 4. for a, b in varied))
            gains = diagnostic['articulaciones'][names[0]]
            saturated |= gains['ganancia_aplicada'] < gains['ganancia_solicitada']
        self.assertTrue(saturated)

    def test_reproducibilidad_api_y_flujo_independiente_de_la_accion(self):
        import opensim

        opensim.Logger.setLevelString('error')
        env = Entorno3CC(PROJECT, PROTOCOL, semilla_paciente=781)
        initial = env.reset()
        first = env.step(ACTION)
        second = env.step(ACTION)
        self.assertNotIn('diagnostico_variabilidad', first['x_t1'])
        self.assertEqual(env.reset(), initial)
        self.assertEqual(env.step(ACTION), first)
        self.assertEqual(env.step(ACTION), second)
        env.reset(semilla_paciente=782)
        other = env.step(ACTION)
        self.assertNotEqual(first['desempeno_posterior']['sha256_marcadores'], other['desempeno_posterior']['sha256_marcadores'])
        self.assertEqual(first['diagnostico_3cc'], other['diagnostico_3cc'])
        env.reset()
        env.step(('puno_gancho', '60'))
        switched = env.step(ACTION)
        a, b = (step['diagnostico_variabilidad'] for step in (second, switched))
        self.assertEqual(a['desplazamiento_fase_fraccion'], b['desplazamiento_fase_fraccion'])
        for name, factors in a['articulaciones'].items():
            self.assertEqual(factors['latente_amplitud'], b['articulaciones'][name]['latente_amplitud'])

    def test_configuracion_cero_equivale_al_3cc_determinista(self):
        base = Entorno3CC(PROJECT, PROTOCOL, use_opensim=False)
        data = {'schema_version': 1, 'parametros': {'sigma_amplitud_relativa': 0., 'sigma_fase_relativa': 0.,
                'fraccion_varianza_mano': .4, 'fraccion_varianza_dedo': .35}}
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'variabilidad.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            null = Entorno3CC(PROJECT, PROTOCOL, use_opensim=False, semilla_paciente=123, config_variabilidad=path)
        base.reset()
        null.reset()
        for action in (ACTION, ('puno_recto', '60'), ACTION):
            observed = null.step(action)
            del observed['diagnostico_variabilidad']
            self.assertEqual(observed, base.step(action))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, default=STAGE.parent)
    PROJECT = parser.parse_args().project.resolve()
    PROTOCOL = PROJECT / 'ampliacion_entorno/protocolo_ejemplo.json'
    unittest.main(argv=[__file__], verbosity=2)
