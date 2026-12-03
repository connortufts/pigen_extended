"""

UMEM ferroelectric switching model (Tung, TED 2026, Eq. 6c-11), ported from umem.va 1.0.1 (devmod = 1)

Source: github.com/chientingtung/umem (MIT license)
Where the paper and the Verilog-A disagree, this follows the Verilog-A
    e.g. Eq. 11b is misprinted; the Verilog-A uses E_f,r = 0.5 * (E +/- sqrt(E^2 + 1e12))
Temperature terms are dropped: with the Verilog-A defaults (ttau0 = 0, c0 = 1, tpr = 0) they are exactly 1

The state is the polarization P of the ferroelectric layer [C/m^2]
    stateFwd = +P_R (forward final state), stateRev = -P_R (reverse final state)

Parameter names (dictionary keys), with the paper symbol and the umem.va model-card name:
    remanentPolarization                P_R             pr          [C/m^2]
    feThickness                         t_FE (L)        tm          [m]
    offsetVoltage                       V_off           voff        [V]
    tau0                                tau_0           tau0        [s]
    activationField0Fwd / Rev           E_A0,f / E_A0,r ea0 / ea0_r [MV/cm]
    merzExponentFwd / Rev               alpha           am / am_r
    distributionSpreadFwd / Rev         a0              a0 / a0_r
    nlsBetaFwd / Rev                    beta            b0 / b0_r
    minorLoopScale1Fwd / Rev            m1              md1 / md1_r
    minorLoopScale2Fwd / Rev            m2              md2 / md2_r
    minorLoopThresholdField             E_x             eth         [V/m]
    minorLoopSmoothing                  delta (Eq. 10c) defd        [V/m]
    dcSmoothing                         delta (Eq. 7c)  dedc        [V/m]
    feedbackField                       gamma           efb         [V/m]
    activationFieldDistribution         Eq. 9a / 9b     pdfmod      'gaussian' or 'logNormal'

"""

import math

from unified_model import UnifiedModel

# Numerical guards from umem.va
EXP_CLAMP_THRESHOLD = 80.0          # `EXPL_THRESHOLD
EXP_CLAMP_MAX = 5.540622384e34      # exp(80), `MAX_EXPL
EXP_CLAMP_MIN = 1.804851387e-35     # exp(-80), `MIN_EXPL
LOG_FLOOR_INPUT = 1.0e-38           # `N_MINLOG
LOG_FLOOR_VALUE = -87.498233534     # ln(1e-38), `LN_N_MINLOG

MINOR_LOOP_TAU = 1e-12              # tau_x of Eq. 10c [s], hard-coded in umem.va
MV_PER_CM_TO_V_PER_M = 1e8          # activation fields are given in MV/cm
FIELD_SMOOTHING = 1e6               # [V/m] smoothing of Eq. 11b and of the Gaussian activation-field floor
POLARIZATION_RATIO_LIMIT = 0.999    # |P / P_R| is kept below this so the NLS factor never pins the state
RATIO_SMOOTHING = 1e-3              # smoothing of the P / P_R limits and of the minor-loop terms


#==============================
# Returns exp(exponent), clamped as umem.va's `lexp` does
# Below -80 it returns exp(-80); above 80 it continues as a straight line instead of overflowing
def clampedExp(exponent):
    if exponent > EXP_CLAMP_THRESHOLD:
        return EXP_CLAMP_MAX * (1.0 + exponent - EXP_CLAMP_THRESHOLD)
    if exponent < -EXP_CLAMP_THRESHOLD:
        return EXP_CLAMP_MIN
    return math.exp(exponent)


#==============================
# Returns ln(value), floored as umem.va's `lln` does: values below 1e-38 give ln(1e-38)
def clampedLog(value):
    return math.log(value) if value > LOG_FLOOR_INPUT else LOG_FLOOR_VALUE


#==============================
# Returns a smooth 0-to-1 step of value: about 0 for value << -smoothing, 0.5 at 0, about 1 for value >> smoothing
# This is umem.va's `smoothstep`, used for SF (Eq. 7c) and the minor-loop tracking weights (Eq. 10c)
def smoothStep(value, smoothing):
    return 0.5 * (value / math.sqrt(value * value + smoothing * smoothing) + 1.0)


#==============================
# Returns a smooth max(value, floor): value never drops below floor
# umem.va calls this `smoothmin`, because floor is the minimum value allowed
def smoothFloor(value, floor, smoothing):
    return 0.5 * (value + floor + math.sqrt((value - floor) * (value - floor) + smoothing * smoothing))


#==============================
# Returns a smooth min(value, ceiling): value never rises above ceiling
# umem.va calls this `smoothmax`, because ceiling is the maximum value allowed
def smoothCeil(value, ceiling, smoothing):
    return 0.5 * (value + ceiling - math.sqrt((value - ceiling) * (value - ceiling) + smoothing * smoothing))


#==============================
# Returns numerator / denominator, or inf when the denominator is 0
# A denominator of 0 means that switching direction is turned off, so its time constant is infinite
def divideOrInf(numerator, denominator):
    return numerator / denominator if denominator > 0.0 else math.inf


# umem.va default values (ferroelectric subset), with this file's parameter names
# Any *Rev parameter not given defaults to its *Fwd value, as in umem.va
FE_DEFAULTS = {
    'remanentPolarization': 0.2,        # [C/m^2]
    'feThickness': 5e-9,                # [m]
    'offsetVoltage': 0.0,               # [V]
    'tau0': 1e-10,                      # [s]
    'activationField0Fwd': 1.0,         # [MV/cm]
    'merzExponentFwd': 1.0,
    'distributionSpreadFwd': 0.0,
    'nlsBetaFwd': 0.0,                  # below 1 turns the NLS factor off
    'minorLoopScale1Fwd': 0.0,
    'minorLoopScale2Fwd': 0.0,
    'minorLoopThresholdField': 5e7,     # [V/m]
    'minorLoopSmoothing': 1e2,          # [V/m]
    'dcSmoothing': 1e4,                 # [V/m]
    'feedbackField': 1e7,               # [V/m]
    'activationFieldDistribution': 'logNormal',
}
# Parameters that have separate forward and reverse values
FWD_REV_PARAMETERS = ('activationField0', 'merzExponent', 'distributionSpread', 'nlsBeta',
                      'minorLoopScale1', 'minorLoopScale2')


#==============================
# Returns a complete parameter dictionary for one material
# Starts from FE_DEFAULTS, applies overrides, then fills each missing *Rev value from its *Fwd value
def feParams(**overrides):
    deviceParams = {**FE_DEFAULTS, **overrides}
    for parameter in FWD_REV_PARAMETERS:
        deviceParams.setdefault(parameter + 'Rev', deviceParams[parameter + 'Fwd'])
    return deviceParams


#==============================
# Returns tuple of (tauFwd, tauRev) [s] for the ferroelectric
# These are the effective time constants of the general equation with stateFwd = +P_R and stateRev = -P_R:
#   dP / dt = (P_R - P) / tauFwd + (-P_R - P) / tauRev
# Matching the paper's Eq. 7 to that form, each is Merz's time constant (Eq. 11a) divided by the NLS factor and SF:
#   tauFwd = tauMerzFwd / (beta_f * (-ln(0.5 - 0.5 P / P_R)) ^ ((beta_f - 1) / beta_f) * SF)
#   tauRev = tauMerzRev / (beta_r * (-ln(0.5 + 0.5 P / P_R)) ^ ((beta_r - 1) / beta_r) * (1 - SF))
# field is the field across the ferroelectric [V/m], offset voltage included
# minorLoopState1 and minorLoopState2 are s1 and s2 of Eq. 10c [C/m^2]
def feTimeConstants(polarization, field, minorLoopState1, minorLoopState2, deviceParams):
    remanentPolarization = deviceParams['remanentPolarization']

    # E_f and E_r of Eq. 11b: the positive and negative parts of the field, smoothed so neither is ever 0
    fieldFwd = smoothFloor(field, 0.0, FIELD_SMOOTHING)
    fieldRev = smoothCeil(field, 0.0, FIELD_SMOOTHING)

    # P / P_R, kept just inside +/-1
    normalizedPolarization = smoothFloor(
        polarization / remanentPolarization, -POLARIZATION_RATIO_LIMIT, RATIO_SMOOTHING)
    normalizedPolarization = smoothCeil(normalizedPolarization, POLARIZATION_RATIO_LIMIT, RATIO_SMOOTHING)

    # Minor-loop distribution factors m_f and m_r (Eq. 10a-b)
    # s1 is measured from -P_R and s2 from +P_R, in units of P_R
    minorLoopState1FromNegative = smoothFloor(1.0 + minorLoopState1 / remanentPolarization, 0.0, RATIO_SMOOTHING)
    minorLoopState2FromPositive = smoothFloor(1.0 - minorLoopState2 / remanentPolarization, 0.0, RATIO_SMOOTHING)
    minorLoopFactorFwd = 1.0 + deviceParams['minorLoopScale1Fwd'] * (
        1.0 - math.exp(-deviceParams['minorLoopScale2Fwd'] * minorLoopState1FromNegative))
    minorLoopFactorRev = 1.0 + deviceParams['minorLoopScale1Rev'] * (
        1.0 - math.exp(-deviceParams['minorLoopScale2Rev'] * minorLoopState2FromPositive))

    # Activation fields E_A,f and E_A,r [V/m] (Eq. 9)
    # The log ratios are 2 * atanh(+/- P / P_R)
    logRatioFwd = clampedLog((1 + normalizedPolarization) / (1 - normalizedPolarization))
    logRatioRev = clampedLog((1 - normalizedPolarization) / (1 + normalizedPolarization))
    baseActivationFieldFwd = MV_PER_CM_TO_V_PER_M * deviceParams['activationField0Fwd'] / minorLoopFactorFwd
    baseActivationFieldRev = MV_PER_CM_TO_V_PER_M * deviceParams['activationField0Rev'] / minorLoopFactorRev
    spreadFwd = 0.5 * deviceParams['distributionSpreadFwd'] * minorLoopFactorFwd * logRatioFwd
    spreadRev = 0.5 * deviceParams['distributionSpreadRev'] * minorLoopFactorRev * logRatioRev
    distribution = deviceParams['activationFieldDistribution']
    if distribution == 'gaussian':          # Eq. 9a
        activationFieldFwd = smoothFloor(baseActivationFieldFwd * (1.0 + spreadFwd), 0.0, FIELD_SMOOTHING)
        activationFieldRev = smoothFloor(baseActivationFieldRev * (1.0 + spreadRev), 0.0, FIELD_SMOOTHING)
    elif distribution == 'logNormal':       # Eq. 9b
        activationFieldFwd = baseActivationFieldFwd * clampedExp(spreadFwd)
        activationFieldRev = baseActivationFieldRev * clampedExp(spreadRev)
    else:
        raise ValueError(f"activationFieldDistribution must be 'gaussian' or 'logNormal', not {distribution!r}")

    # SF (Eq. 7c): about 1 under forward field, about 0 under reverse field
    # The feedbackField * P / P_R term creates the DC hysteresis
    smoothingFunction = smoothStep(field + deviceParams['feedbackField'] * normalizedPolarization,
                                   deviceParams['dcSmoothing'])

    # Merz's law (Eq. 11a): tau = tau0 * exp((E_A / E) ^ alpha), using umem.va's clamped exponential
    tauMerzFwd = deviceParams['tau0'] / clampedExp(-((activationFieldFwd / fieldFwd) ** deviceParams['merzExponentFwd']))
    tauMerzRev = deviceParams['tau0'] / clampedExp(-((-activationFieldRev / fieldRev) ** deviceParams['merzExponentRev']))

    # NLS factors of Eq. 7a-b; umem.va leaves them out when beta < 1
    nlsBetaFwd = deviceParams['nlsBetaFwd']
    nlsBetaRev = deviceParams['nlsBetaRev']
    nlsFactorFwd = 1.0
    nlsFactorRev = 1.0
    if nlsBetaFwd >= 1:
        nlsFactorFwd = nlsBetaFwd * (-clampedLog(0.5 - 0.5 * normalizedPolarization)) ** (1 - 1 / nlsBetaFwd)
    if nlsBetaRev >= 1:
        nlsFactorRev = nlsBetaRev * (-clampedLog(0.5 + 0.5 * normalizedPolarization)) ** (1 - 1 / nlsBetaRev)

    tauFwd = divideOrInf(tauMerzFwd, nlsFactorFwd * smoothingFunction)
    tauRev = divideOrInf(tauMerzRev, nlsFactorRev * (1.0 - smoothingFunction))
    return tauFwd, tauRev


#==============================
# Returns tuple of (minorLoopState1, minorLoopState2) after a substep of length substepLength
# These are s1 and s2 of Eq. 10c, which remember P from the last switching event to model minor loops:
#   s1 follows P while the field is strongly negative (below -E_x), and holds otherwise
#   s2 follows P while the field is strongly positive (above +E_x), and holds otherwise
# Eq. 10c is solved exactly over the substep, like the main state
def updateMinorLoopStates(polarization, field, minorLoopState1, minorLoopState2, substepLength, deviceParams):
    thresholdField = deviceParams['minorLoopThresholdField']
    smoothing = deviceParams['minorLoopSmoothing']
    trackingWeight1 = smoothStep(-field - thresholdField, smoothing)
    trackingWeight2 = smoothStep(field - thresholdField, smoothing)
    minorLoopState1 = polarization + (minorLoopState1 - polarization) * math.exp(
        -trackingWeight1 * substepLength / MINOR_LOOP_TAU)
    minorLoopState2 = polarization + (minorLoopState2 - polarization) * math.exp(
        -trackingWeight2 * substepLength / MINOR_LOOP_TAU)
    return minorLoopState1, minorLoopState2


#==============================
# Two-terminal ferroelectric capacitor (UMEM devmod = 1)
# The field across the ferroelectric is simply (V + V_off) / t_FE
# Used to check the port against the paper's figures; FefetPhysics (physics.py) adds the FeFET gate stack
class FeCapPhysics(UnifiedModel):
    state_name = 'polarization'
    materials = ('HZO', 'ZHO')
    # Fits from the paper:
    #   HZO: Fig. 5-6 (data of Alessandri et al., TED 2019); feThickness and remanentPolarization from the repo's testbench
    #   ZHO: Fig. 7 (data of Cao et al.); remanentPolarization, feThickness and the minor-loop terms are not given there
    #        and are placeholders
    materialParams = {
        'HZO': feParams(feThickness=8e-9, remanentPolarization=0.2, tau0=400e-9,
                        activationField0Fwd=2.0, activationField0Rev=1.95, distributionSpreadFwd=0.2,
                        nlsBetaFwd=2.0, merzExponentFwd=3.4, offsetVoltage=-0.08,
                        minorLoopScale1Fwd=0.18, minorLoopScale1Rev=0.07, minorLoopScale2Fwd=5.0),
        'ZHO': feParams(feThickness=8e-9, remanentPolarization=0.2, tau0=50e-9,
                        activationField0Fwd=6.8, distributionSpreadFwd=0.2, distributionSpreadRev=0.3,
                        nlsBetaFwd=2.0, merzExponentFwd=3.0, offsetVoltage=-0.31),
    }

    #==============================
    # Returns the parameter dictionary of the material (see the table at the top of this file)
    def params(self, material, voltageWaveform):
        return self.materialParams[material]

    #==============================
    # Returns the field across the ferroelectric [V/m], offset voltage included
    # For a capacitor the whole applied voltage is across the ferroelectric
    # polarization is unused here; FefetPhysics needs it for the depolarization field
    def feField(self, polarization, voltage, deviceParams):
        return (voltage + deviceParams['offsetVoltage']) / deviceParams['feThickness']

    #==============================
    # Returns tuple of (initialPolarization, (minorLoopState1, minorLoopState2))
    # Each pulse starts from the fully opposite state: -P_R for a forward pulse, +P_R for a reverse pulse
    # The minor-loop states start at P, their DC solution of Eq. 10c
    def initialState(self, voltageWaveform, deviceParams):
        initialPolarization = -self.polarity(voltageWaveform) * deviceParams['remanentPolarization']
        return initialPolarization, (initialPolarization, initialPolarization)

    #==============================
    # Returns tuple of (tauFwd, tauRev, stateFwd, stateRev); the final states are +P_R and -P_R
    def timeConstants(self, polarization, voltage, current, auxStates, deviceParams):
        field = self.feField(polarization, voltage, deviceParams)
        minorLoopState1, minorLoopState2 = auxStates
        tauFwd, tauRev = feTimeConstants(polarization, field, minorLoopState1, minorLoopState2, deviceParams)
        remanentPolarization = deviceParams['remanentPolarization']
        return tauFwd, tauRev, remanentPolarization, -remanentPolarization

    #==============================
    # Returns the minor-loop states after the substep
    def updateAux(self, polarization, voltage, current, auxStates, substepLength, deviceParams):
        field = self.feField(polarization, voltage, deviceParams)
        minorLoopState1, minorLoopState2 = auxStates
        return updateMinorLoopStates(polarization, field, minorLoopState1, minorLoopState2, substepLength,
                                     deviceParams)

    #==============================
    # Returns the polarization that normalize_state() divides by: the largest P_R of all materials
    # normalize_state() is not given the material, so one value is used for all of them
    def normalizationPolarization(self):
        return max(params['remanentPolarization'] for params in self.materialParams.values())

    #==============================
    # Returns the polarization mapped onto [-1, 1] (DevicePhysics interface, called by core)
    # A larger normalized state must mean a lower current; +P is the low-resistance / low-Vt state, hence the minus sign
    def normalize_state(self, polarization):
        return -polarization / self.normalizationPolarization()

    #==============================
    # Returns the normalized state at the start of a pulse (DevicePhysics interface, called by core)
    # voltage is the pulse's plateau voltage; this must agree with normalize_state() of initialState()
    def initial_state(self, voltage):
        return 1.0 if voltage > 0 else -1.0
