from .umem_fe import FeCapPhysics

VACUUM_PERMITTIVITY = 8.8542e-12   # [F/m]


#==============================
# Polarization of a metal / ferroelectric / interlayer / Si FeFET gate stack under a gate write pulse
# Switching is UMEM's ferroelectric model (umem_fe.py); this class only changes the field across the ferroelectric
# With the Si surface potential folded into flatBandVoltage, charge balance across the stack gives
#
#   V_FE = (C_IL * (V_G - V_FB) - (1 - screeningFraction) * P) / (C_FE + C_IL)
#
# The -P term is the depolarization field
# screeningFraction is the fraction of P compensated by interface / trapped charge
#   Without it (screeningFraction = 0) a remanent P of 0.2 C/m^2 puts about 3 V across the ferroelectric at V_G = 0,
#   and the state does not retain
# All gate-stack values are placeholders until fitted (see the plan's Phase 2)
class FefetPhysics(FeCapPhysics):
    gateStack = {
        'feRelativePermittivity': 30.0,         # HZO is about 30; the UMEM testbench uses epar = 34
        'interlayerRelativePermittivity': 3.9,  # SiO2 interlayer
        'interlayerThickness': 1e-9,            # [m]
        'flatBandVoltage': 0.0,                 # flat-band voltage plus pinned Si surface potential [V]
        'screeningFraction': 0.9,               # fraction of P compensated by interface charge
    }
    initial_time = 1e-11
    # Placeholder write ranges and stride-split voltages; replace with values from the dataset generator's sweep
    split_voltages = {'HZO': (3.0, -3.0), 'ZHO': (5.0, -5.0)}
    design_space = {
        'HZO': {'pos': (3.0, 5.0), 'neg': (-5.0, -3.0)},
        'ZHO': {'pos': (5.0, 7.0), 'neg': (-7.0, -5.0)},
    }

    #==============================
    # Returns the field across the ferroelectric [V/m], offset voltage included
    # voltage is the gate voltage V_G; the stack's charge balance (above) sets how much of it is across the ferroelectric
    def feField(self, polarization, voltage, deviceParams):
        gateStack = self.gateStack
        feCapacitance = (VACUUM_PERMITTIVITY * gateStack['feRelativePermittivity']
                         / deviceParams['feThickness'])                                 # C_FE per area [F/m^2]
        interlayerCapacitance = (VACUUM_PERMITTIVITY * gateStack['interlayerRelativePermittivity']
                                 / gateStack['interlayerThickness'])                    # C_IL per area [F/m^2]
        unscreenedPolarization = (1.0 - gateStack['screeningFraction']) * polarization
        feVoltage = ((interlayerCapacitance * (voltage - gateStack['flatBandVoltage']) - unscreenedPolarization)
                     / (feCapacitance + interlayerCapacitance))                        # V_FE
        return (feVoltage + deviceParams['offsetVoltage']) / deviceParams['feThickness']

    #==============================
    # Returns endurance [cycles] of one write pulse (DevicePhysics interface, called by core/cvae)
    # Not written yet: the plan is interlayer breakdown (Phase 3)
    def endurance(self, current, voltage, timeSteps, material):
        raise NotImplementedError('FeFET endurance (interlayer breakdown) is not written yet; see the plan, Phase 3.')
