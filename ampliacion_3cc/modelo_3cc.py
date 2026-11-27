"""Integración del controlador de tres compartimentos de Xia y Frey Law."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Estado3CC:
    reposo: float = 1.
    activo: float = 0.
    fatigado: float = 0.

    @property
    def capacidad_residual(self):
        return self.reposo + self.activo


@dataclass(frozen=True)
class Parametros3CC:
    fatiga: float
    recuperacion: float
    desarrollo: float
    relajacion: float
    paso_maximo_s: float

    def __post_init__(self):
        for value in (self.fatiga, self.recuperacion, self.desarrollo, self.relajacion, self.paso_maximo_s):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError('Las tasas y el paso de integración del 3CC deben ser finitos y positivos')
        salida_maxima = max(self.desarrollo, self.relajacion + self.fatiga, self.recuperacion)
        if self.paso_maximo_s * salida_maxima > 1.:
            raise ValueError('Paso de Euler demasiado grande para conservar los compartimentos')

    def avanzar(self, estado, demanda, duracion_s):
        """Integra con demanda constante en el intervalo y conserva la masa total."""
        if not 0. <= demanda <= 1. or not math.isfinite(duracion_s) or duracion_s < 0.:
            raise ValueError('La demanda debe estar en [0, 1] y la duración debe ser finita y no negativa')
        if duracion_s == 0. or (demanda == 0. and estado == Estado3CC()):
            return estado
        pasos = math.ceil(duracion_s / self.paso_maximo_s)
        dt = duracion_s / pasos
        reposo, activo, fatigado = estado.reposo, estado.activo, estado.fatigado
        for _ in range(pasos):
            diferencia = demanda - activo
            if diferencia >= 0.:
                activacion = self.desarrollo * min(diferencia, reposo) * dt
            else:
                activacion = self.relajacion * diferencia * dt
            fatiga = self.fatiga * activo * dt
            recuperacion = self.recuperacion * fatigado * dt
            reposo += recuperacion - activacion
            activo += activacion - fatiga
            fatigado += fatiga - recuperacion
        return Estado3CC(reposo, activo, fatigado)
