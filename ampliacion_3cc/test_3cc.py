import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from entorno_3cc import COORDENADAS, DEDOS, Entorno3CC, STAGE
from modelo_3cc import Estado3CC, Parametros3CC

PARAMS = Parametros3CC(.00980, .00064, 10., 10., .01)


class ModeloTests(unittest.TestCase):
    def test_conservacion_continuidad_y_recuperacion(self):
        rested = Estado3CC()
        self.assertEqual(PARAMS.avanzar(rested, 0., 30.), rested)
        loaded = PARAMS.avanzar(rested, .6, 45.)
        self.assertGreater(loaded.activo, .59)
        self.assertGreater(loaded.fatigado, .2)
        stopped = PARAMS.avanzar(loaded, 0., 30.)
        self.assertLess(stopped.activo, 1e-10)
        self.assertGreater(stopped.capacidad_residual, loaded.capacidad_residual)
        exhausted = PARAMS.avanzar(loaded, 1., 1000.)
        self.assertLess(exhausted.capacidad_residual, .07)
        for state in (loaded, stopped, exhausted):
            self.assertAlmostEqual(state.reposo + state.activo + state.fatigado, 1., places=11)
            self.assertGreaterEqual(min(state.reposo, state.activo, state.fatigado), -1e-12)

    def test_carga_isometrica_y_convergencia(self):
        fine = replace(PARAMS, paso_maximo_s=.001)
        for at, before_failure in ((105., True), (107., False)):
            coarse_state = PARAMS.avanzar(Estado3CC(), .5, at)
            fine_state = fine.avanzar(Estado3CC(), .5, at)
            self.assertEqual(coarse_state.capacidad_residual > .5, before_failure)
            self.assertAlmostEqual(coarse_state.fatigado, fine_state.fatigado, delta=1e-5)

    def test_rechaza_entradas_invalidas(self):
        with self.assertRaises(ValueError):
            replace(PARAMS, paso_maximo_s=1.)
        for load, seconds in ((1.01, 1.), (.1, -1.), (float('nan'), 2.)):
            with self.assertRaises(ValueError):
                PARAMS.avanzar(Estado3CC(), load, seconds)


class EntornoTests(unittest.TestCase):
    def test_demanda_de_las_doce_acciones(self):
        env = Entorno3CC(PROJECT, PROJECT / 'ampliacion_entorno/protocolo_ejemplo.json', use_opensim=False)
        self.assertEqual(len(env.acciones), 12)
        manifest = env.manifiesto()
        anchors = {'cierre_apertura_mano': 4.2, 'posicion_mesa': 19., 'puno_gancho': 13., 'puno_recto': 7.9}
        for action in manifest['acciones']:
            expected = anchors[action['ejercicio']] / 132. * int(action['nivel']) / 100.
            self.assertEqual(set(action['pico_demanda_relativa_por_dedo']), set(DEDOS))
            for value in action['pico_demanda_relativa_por_dedo'].values():
                self.assertAlmostEqual(value, expected, places=6)

    def test_transicion_y_reinicio_con_api(self):
        import opensim

        opensim.Logger.setLevelString('error')
        with TemporaryDirectory() as folder:
            protocol = Path(folder) / 'protocolo.json'
            protocol.write_text(json.dumps({'schema_version': 1, 'horizonte_repeticiones': 3,
                                            'pausas_despues_de_repeticion_s': {'1': 20.}}), encoding='utf-8')
            env = Entorno3CC(PROJECT, protocol)
            first_context = env.reset()
            with self.assertRaises(ValueError):
                env.step(('posicion_mesa', '90'))
            self.assertEqual(env.observar(), first_context)
            first = env.step(('posicion_mesa', '80'))
            self.assertEqual(first['x_t'], first_context)
            self.assertNotIn('diagnostico_3cc', first['x_t1'])
            self.assertTrue(first['desempeno_posterior']['sha256_marcadores'])
            diag = first['diagnostico_3cc']
            self.assertGreater(diag['compartimentos_fin_repeticion']['menique']['fatigado'],
                               diag['compartimentos_despues_pausa']['menique']['fatigado'])
            self.assertGreater(diag['compartimentos_despues_pausa']['menique']['fatigado'], 0.)
            second = env.step(('puno_gancho', '60'))
            self.assertEqual(first['x_t1'], second['x_t'])
            self.assertEqual(diag['compartimentos_despues_pausa'], second['diagnostico_3cc']['compartimentos_inicio'])
            for name, dedo in COORDENADAS.items():
                expected = diag['capacidad_inicio_grados'][name] * (1. - diag['compartimentos_despues_pausa'][dedo]['fatigado'])
                self.assertAlmostEqual(second['diagnostico_3cc']['capacidad_inicio_grados'][name], expected)
            self.assertTrue(env.step(('puno_recto', '40'))['terminal'])
            self.assertEqual(env.reset(), first_context)
            self.assertEqual(env.step(('posicion_mesa', '80')), first)

    def test_interfaz_con_las_politicas_existentes(self):
        sys.path.insert(0, str(PROJECT / 'ampliacion_politicas'))
        from politicas import POLICIES, create_policy, load_configuration

        config = load_configuration(PROJECT / 'ampliacion_politicas/config_politicas.json')
        env = Entorno3CC(PROJECT, PROJECT / 'ampliacion_entorno/protocolo_ejemplo.json', use_opensim=False)
        for name in POLICIES:
            context = env.reset()
            policy = create_policy(name, env.acciones, 42, config)
            action = policy.elegir(context)
            step = env.step(action)
            policy.actualizar(context, action, step['r_t'], step['x_t1'], step['terminal'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, default=STAGE.parent)
    PROJECT = parser.parse_args().project.resolve()
    unittest.main(argv=[sys.argv[0]], verbosity=2)
