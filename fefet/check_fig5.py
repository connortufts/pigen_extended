"""

Plots UMEM ferroelectric P-t curves on the axes of the paper's Fig. 5 (Tung, TED 2026), to check the port by eye

Fig. 5 does not list its pulse amplitudes (they come from Alessandri et al., TED 2019), so this sweeps amplitudes
The family of curves should span the same switching times (fastest about 0.5 us, slowest barely moving by 1 ms)
and have the same shape

    python -m fefet.check_fig5 [--device fecap|fefet] [--material HZO] [--output path.png]

"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from fefet.physics import FefetPhysics
from fefet.umem_fe import FeCapPhysics

C_PER_M2_TO_UC_PER_CM2 = 100.0   # the paper plots polarization in uC/cm^2


#==============================
# Simulates one constant-voltage pulse per amplitude and saves the P-t curves as a PNG
# Default output: fefet/figures/fig5_<device>_<material>.png
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('fecap', 'fefet'), default='fecap')
    parser.add_argument('--material', default='HZO')
    parser.add_argument('--output', default=None, help='default: fefet/figures/fig5_<device>_<material>.png')
    arguments = parser.parse_args()
    outputPath = arguments.output
    if outputPath is None:
        figureDirectory = Path(__file__).parent / 'figures'
        figureDirectory.mkdir(exist_ok=True)
        outputPath = figureDirectory / f'fig5_{arguments.device}_{arguments.material.lower()}.png'

    if arguments.device == 'fecap':
        physics = FeCapPhysics()
        amplitudes = np.linspace(0.8, 2.0, 9)    # capacitor: the whole voltage is across the ferroelectric
    else:
        physics = FefetPhysics()
        amplitudes = np.linspace(1.8, 4.0, 9)    # FeFET: only part of the gate voltage is across the ferroelectric

    time = torch.logspace(-8, -3, 400, dtype=torch.float64)
    timeSteps = torch.diff(time, prepend=torch.tensor([0.0], dtype=time.dtype))
    zeroCurrent = torch.zeros_like(time)
    plt.figure(figsize=(5, 4))
    for amplitude in amplitudes:
        voltageWaveform = torch.full_like(time, amplitude)
        polarization = physics.simulate(timeSteps, voltageWaveform, zeroCurrent, arguments.material)
        plt.semilogx(time.numpy(), polarization.numpy() * C_PER_M2_TO_UC_PER_CM2, label=f'{amplitude:.2f} V')
    plt.xlim(1e-7, 1e-3)
    plt.ylim(-25, 25)
    plt.xlabel('Time (s)')
    plt.ylabel('Polarization (uC/cm$^2$)')
    plt.title(f'UMEM FE port: {arguments.device} {arguments.material}')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(outputPath, dpi=150)
    print(f'Saved {outputPath}')


if __name__ == '__main__':
    main()
