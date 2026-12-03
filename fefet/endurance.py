"""

RRAM write endurance, copied from rram/endurance.py when the fefet folder was created
Not used by FefetPhysics yet; FeFET endurance (interlayer breakdown) replaces it in Phase 3 of the plan

Endurance = failure time / switching time, both Arrhenius expressions evaluated at the pulse's peak Joule temperature

"""

import numpy as np
import torch
from typing import Tuple, Dict


#==============================
# Computes the endurance [cycles] of one write pulse from its current, voltage and time steps
class EnduranceCalculator:

    #==============================
    # switchingBarriers: per material, the switching barrier U_s [eV] (RRAMPhysics' Eag)
    def __init__(self, switchingBarriers):
        self.boltzmannConstant = 1.380649e-23       # [J/K]
        self.elementaryCharge = 1.60217663e-19      # [C]
        self.ambientTemperature = 273 + 25          # [K]
        self.atomicDistance = 0.25e-9               # [m]
        self.oxideThickness = 5e-9                  # [m]
        self.attemptFrequency = 1e13                # [Hz]
        self.thermalTimeConstant = 2.3e-10          # effective thermal time constant [s]
        self.materialParams = {
            'HfO2': {
                'switchingBarrier': switchingBarriers['HfO2'],     # U_s [eV]
                'failureBarrier': 1.74,                            # U_f [eV], larger than Eag
                'thermalCapacitance': 3.1825e-16,                  # effective thermal capacitance [J/K]
            },
            'Al2O3': {
                'switchingBarrier': switchingBarriers['Al2O3'],
                'failureBarrier': 1.35,
                'thermalCapacitance': 3.112e-16,
            },
            'TiO2': {
                'switchingBarrier': switchingBarriers['TiO2'],
                'failureBarrier': 1.96,
                'thermalCapacitance': 3.3234e-16,
            }
        }
        self.currentMaterial = 'HfO2'

    #==============================
    # Returns the peak Joule-heating temperature [K] of one pulse (implicit Euler, as in rram.va)
    def calculateTemperature(self, current: torch.Tensor, voltage: torch.Tensor, timeSteps: torch.Tensor) -> float:
        thermalCapacitance = self.materialParams[self.currentMaterial]['thermalCapacitance']
        power = (voltage * current).abs().detach().cpu().double().numpy()
        temperature = peakTemperature = self.ambientTemperature
        for timeStep, powerAtStep in zip(timeSteps.detach().cpu().double().numpy(), power):
            heating = powerAtStep / thermalCapacitance + self.ambientTemperature / self.thermalTimeConstant
            temperature = (temperature + timeStep * heating) / (1 + timeStep / self.thermalTimeConstant)
            peakTemperature = max(peakTemperature, temperature)
        return float(peakTemperature)

    #==============================
    # Returns the time [s] for a barrier of barrierEv [eV] to be crossed at this voltage and temperature (Arrhenius)
    def barrierCrossingTime(self, barrierEv: float, voltage: float, temperature: float) -> float:
        barrierJoules = barrierEv * self.elementaryCharge
        thermalEnergy = self.boltzmannConstant * temperature
        fieldLowering = self.elementaryCharge * abs(voltage) * self.atomicDistance / (2 * self.oxideThickness)
        return ((2 * self.oxideThickness) / (self.attemptFrequency * self.atomicDistance)
                * np.exp(barrierJoules / thermalEnergy) * np.exp(-fieldLowering / thermalEnergy))

    #==============================
    # Returns the switching time [s]: crossing time of the switching barrier U_s
    def calculateRunTime(self, voltage: float, temperature: float) -> float:
        switchingBarrier = self.materialParams[self.currentMaterial]['switchingBarrier']
        return self.barrierCrossingTime(switchingBarrier, voltage, temperature)

    #==============================
    # Returns the failure time [s]: crossing time of the failure barrier U_f
    def calculateFailureTime(self, voltage: float, temperature: float) -> float:
        failureBarrier = self.materialParams[self.currentMaterial]['failureBarrier']
        return self.barrierCrossingTime(failureBarrier, voltage, temperature)

    #==============================
    # Returns tuple of (endurance, metrics) for one pulse
    # endurance is failure time / switching time [cycles]; metrics is a dict of the intermediate values
    def calculateEndurance(self, current: torch.Tensor, voltage: torch.Tensor, timeSteps: torch.Tensor,
                           material: str = 'HfO2') -> Tuple[float, Dict]:
        self.updateMaterial(material)

        temperature = self.calculateTemperature(current, voltage, timeSteps)
        meanCurrent, meanVoltage = current.mean().item(), voltage.mean().item()
        runTime = self.calculateRunTime(meanVoltage, temperature)
        failureTime = self.calculateFailureTime(meanVoltage, temperature)
        endurance = failureTime / runTime

        metrics = {
            'temperature': temperature,
            'run_time': runTime,
            'failure_time': failureTime,
            'endurance_cycles': endurance,
            'current': meanCurrent,
            'voltage': meanVoltage,
            'run_energy': abs(meanCurrent * meanVoltage * runTime),
            'failure_energy': abs(meanCurrent * meanVoltage * failureTime)
        }

        return endurance, metrics

    #==============================
    # Selects the material whose parameters the other methods use
    def updateMaterial(self, material: str):
        if material not in self.materialParams:
            raise ValueError(f"Unknown material: {material}")
        self.currentMaterial = material
