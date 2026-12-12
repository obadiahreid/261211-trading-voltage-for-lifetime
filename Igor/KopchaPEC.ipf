#pragma TextEncoding = "UTF-8"
#pragma rtGlobals = 3

// Igor Pro reconstruction of the Kopcha et al. detailed-balance PEC model.
// The current geometry is 131 nm BHJ and 98 nm ETL, matching the Python model.

Constant kKopchaBoltzmannJPerK = 1.380649e-23
Constant kKopchaElementaryChargeC = 1.602176634e-19
StrConstant ksKopchaDataFolder = "root:packages:KopchaPEC"


// Create the model data folder and return a labeled wave of default parameters.
// Args:
//     None.
// Returns:
//     Wave: Double-precision parameter wave with names and units in labels/notes.
Function/WAVE KopchaMakeParameters()
    NewDataFolder/O root:packages
    NewDataFolder/O root:packages:KopchaPEC

    Make/O/D/N=18 root:packages:KopchaPEC:parameters
    Wave parameters = root:packages:KopchaPEC:parameters

    SetDimLabel 0, 0, generationRateCm3S, parameters
    SetDimLabel 0, 1, recombinationCm3S, parameters
    SetDimLabel 0, 2, mobilityCm2VS, parameters
    SetDimLabel 0, 3, temperatureK, parameters
    SetDimLabel 0, 4, builtInVoltageV, parameters
    SetDimLabel 0, 5, exchangeCurrentACm2, parameters
    SetDimLabel 0, 6, tafelInverseV, parameters
    SetDimLabel 0, 7, donorOxidationV, parameters
    SetDimLabel 0, 8, bhjReductionV, parameters
    SetDimLabel 0, 9, hydrogenReductionV, parameters
    SetDimLabel 0, 10, singletEnergyEV, parameters
    SetDimLabel 0, 11, radiativeScale, parameters
    SetDimLabel 0, 12, referenceVocV, parameters
    SetDimLabel 0, 13, incidentPowerWCm2, parameters
    SetDimLabel 0, 14, simulationTimeS, parameters
    SetDimLabel 0, 15, bhjThicknessNm, parameters
    SetDimLabel 0, 16, etlThicknessNm, parameters
    SetDimLabel 0, 17, absoluteToleranceCm3, parameters

    // Revised SI Table S2 (PDF p. 25) reports G = 1.3e22 cm^-3 s^-1.
    parameters[%generationRateCm3S] = 9.4e21
    parameters[%recombinationCm3S] = 3.9e-11
    parameters[%mobilityCm2VS] = 5e-5
    parameters[%temperatureK] = 300
    parameters[%builtInVoltageV] = 0.8328
    parameters[%exchangeCurrentACm2] = 8.7e-5
    parameters[%tafelInverseV] = 19.2
    parameters[%donorOxidationV] = 5.42
    parameters[%bhjReductionV] = 4.05
    parameters[%hydrogenReductionV] = 4.38
    parameters[%singletEnergyEV] = 1.55
    parameters[%radiativeScale] = 1e-5
    parameters[%referenceVocV] = 0.8
    parameters[%incidentPowerWCm2] = 0.1
    parameters[%simulationTimeS] = 200e-6
    parameters[%bhjThicknessNm] = 131
    parameters[%etlThicknessNm] = 98
    // IntegrateODE /E is a solver-specific scale near 1e-6 of G; it is
    // deliberately not SciPy's state-space atol (1e3 cm^-3).
    parameters[%absoluteToleranceCm3] = 1e14

    Note/K parameters, "Kopcha et al. PEC model;BHJ thickness:nm;ETL thickness:nm;densities:cm^-3;rates:s^-1"
    return parameters
End


// Return the existing parameter wave or create it when absent.
// Args:
//     None.
// Returns:
//     Wave: Persistent labeled parameter wave.
Function/WAVE KopchaGetParameters()
    Wave/Z parameters = root:packages:KopchaPEC:parameters
    if (!WaveExists(parameters))
        KopchaMakeParameters()
    endif
    Wave outputParameters = root:packages:KopchaPEC:parameters
    return outputParameters
End


// Calculate the thermal voltage k_B*T/q.
// Args:
//     parameters: Labeled model parameter wave.
// Returns:
//     Variable: Thermal voltage in volts.
Function/D KopchaThermalVoltageV(parameters)
    Wave parameters
    return kKopchaBoltzmannJPerK * parameters[%temperatureK] / kKopchaElementaryChargeC
End


// Convert a favorable transfer magnitude into the ETL reduction potential.
// Args:
//     deltaGRedV: Nonnegative favorable transfer magnitude in volts.
//     parameters: Labeled model parameter wave.
// Returns:
//     Variable: ETL reduction potential versus vacuum in volts.
Function/D KopchaETLReductionPotentialV(deltaGRedV, parameters)
    Variable deltaGRedV
    Wave parameters

    if (deltaGRedV < 0)
        printf "KopchaETLReductionPotentialV error: deltaGRedV must be nonnegative.\r"
        return NaN
    endif
    return parameters[%bhjReductionV] + deltaGRedV
End


// Calculate the empirically scaled external radiative efficiency.
// Args:
//     deltaGRedV: Nonnegative favorable transfer magnitude in volts.
//     parameters: Labeled model parameter wave.
// Returns:
//     Variable: Dimensionless external radiative efficiency.
Function/D KopchaRadiativeEfficiency(deltaGRedV, parameters)
    Variable deltaGRedV
    Wave parameters

    Variable etlReductionV = KopchaETLReductionPotentialV(deltaGRedV, parameters)
    Variable chargeSeparatedEnergyEV = parameters[%donorOxidationV] - etlReductionV
    Variable deltaGCSToS1EV = chargeSeparatedEnergyEV - parameters[%singletEnergyEV]
    Variable equilibriumRatio = exp(deltaGCSToS1EV / KopchaThermalVoltageV(parameters))
    return parameters[%radiativeScale] * equilibriumRatio / (1 + equilibriumRatio)
End


// Recover the calibrated 300 K blackbody generation rate from the 0.8 V target.
// Args:
//     parameters: Labeled model parameter wave.
// Returns:
//     Variable: Volumetric dark generation rate in cm^-3 s^-1.
Function/D KopchaDarkGenerationRateCm3S(parameters)
    Wave parameters

    Variable phiZero = KopchaRadiativeEfficiency(0, parameters)
    Variable exponent = exp(parameters[%referenceVocV] / KopchaThermalVoltageV(parameters)) - 1
    return parameters[%generationRateCm3S] * phiZero / exponent
End


// Calculate the drift-diffusion extraction rate for one layer.
// Args:
//     voltageV: Applied potential in volts.
//     isETL: Zero for the BHJ layer or one for the ETL layer.
//     parameters: Labeled model parameter wave.
// Returns:
//     Variable: Layer extraction rate in s^-1, or NaN if it is negative.
Function/D KopchaExtractionRateS(voltageV, isETL, parameters)
    Variable voltageV, isETL
    Wave parameters

    Variable bhjLengthCm = parameters[%bhjThicknessNm] * 1e-7
    Variable etlLengthCm = parameters[%etlThicknessNm] * 1e-7
    Variable totalLengthCm = bhjLengthCm + etlLengthCm
    Variable layerLengthCm = bhjLengthCm
    if (isETL)
        layerLengthCm = etlLengthCm
    endif

    Variable thermalVoltageV = KopchaThermalVoltageV(parameters)
    Variable mobility = parameters[%mobilityCm2VS]
    Variable rateS = mobility * thermalVoltageV / (6 * layerLengthCm^2)
    rateS -= mobility * (voltageV - parameters[%builtInVoltageV]) / (totalLengthCm * layerLengthCm)
    if (rateS < 0)
        printf "KopchaExtractionRateS error: negative rate at V=%.6g V.\r", voltageV
        return NaN
    endif
    return rateS
End


// Evaluate the three coupled carrier-population derivatives for IntegrateODE.
// Args:
//     coefficients: Labeled coefficient wave; first three values are initial states.
//     timeS: Integration time in seconds.
//     state: Carrier-density wave [p, n_BHJ, n_ETL] in cm^-3.
//     derivative: Output derivative wave in cm^-3 s^-1.
// Returns:
//     Variable: Zero on successful derivative evaluation.
Function KopchaPopulationODE(coefficients, timeS, state, derivative)
    Wave coefficients, state, derivative
    Variable timeS

    Variable hole = max(state[0], 0)
    Variable bhjElectron = max(state[1], 0)
    Variable etlElectron = max(state[2], 0)
    Variable extraction = min(coefficients[%kExBHJS] * hole, coefficients[%kExETLS] * etlElectron)
    Variable recombination = coefficients[%recombinationCm3S] * hole * bhjElectron

    derivative[0] = coefficients[%generationRateCm3S] - recombination - extraction
    derivative[1] = coefficients[%generationRateCm3S] - recombination
    derivative[1] -= coefficients[%kForwardS] * bhjElectron
    derivative[1] += coefficients[%kReverseS] * etlElectron
    derivative[2] = coefficients[%kForwardS] * bhjElectron
    derivative[2] -= coefficients[%kReverseS] * etlElectron + extraction
    return 0
End


// Integrate one voltage/offset population trajectory to 200 microseconds.
// Args:
//     voltageV: Applied potential in volts.
//     deltaGRedV: Nonnegative favorable transfer magnitude in volts.
//     parameters: Labeled model parameter wave.
//     finalState: Three-point output wave [p, n_BHJ, n_ETL] in cm^-3.
// Returns:
//     Variable: Maximum absolute endpoint derivative divided by generation.
Function/D KopchaSolvePoint(voltageV, deltaGRedV, parameters, finalState)
    Variable voltageV, deltaGRedV
    Wave parameters, finalState

    if (numpnts(finalState) != 3)
        printf "KopchaSolvePoint error: finalState must contain three points.\r"
        return NaN
    endif

    Variable kExBHJS = KopchaExtractionRateS(voltageV, 0, parameters)
    Variable kExETLS = KopchaExtractionRateS(voltageV, 1, parameters)
    // The contacted device includes drift; contact-free SSMC retains diffusion only.
    Variable kForwardS = kExETLS
    Variable kReverseS = kForwardS * exp(-deltaGRedV / KopchaThermalVoltageV(parameters))
    if (numtype(kExBHJS) != 0 || numtype(kExETLS) != 0)
        return NaN
    endif

    Make/FREE/D/N=9 coefficients = 0
    SetDimLabel 0, 0, p0, coefficients
    SetDimLabel 0, 1, nBHJ0, coefficients
    SetDimLabel 0, 2, nETL0, coefficients
    SetDimLabel 0, 3, generationRateCm3S, coefficients
    SetDimLabel 0, 4, recombinationCm3S, coefficients
    SetDimLabel 0, 5, kExBHJS, coefficients
    SetDimLabel 0, 6, kExETLS, coefficients
    SetDimLabel 0, 7, kForwardS, coefficients
    SetDimLabel 0, 8, kReverseS, coefficients
    coefficients[%generationRateCm3S] = parameters[%generationRateCm3S]
    coefficients[%recombinationCm3S] = parameters[%recombinationCm3S]
    coefficients[%kExBHJS] = kExBHJS
    coefficients[%kExETLS] = kExETLS
    coefficients[%kForwardS] = kForwardS
    coefficients[%kReverseS] = kReverseS

    Make/FREE/D/N=2 time_points_s = {0, parameters[%simulationTimeS]}
    Make/FREE/D/N=(2, 3) species = 0
    species[0][] = coefficients[q]

    IntegrateODE/Q/E=(parameters[%absoluteToleranceCm3])/M=3/U=1000000/X=time_points_s KopchaPopulationODE, coefficients, species

    finalState[0] = max(species[1][0], 0)
    finalState[1] = max(species[1][1], 0)
    finalState[2] = max(species[1][2], 0)
    if (numtype(finalState[0] + finalState[1] + finalState[2]) != 0)
        printf "KopchaSolvePoint error: IntegrateODE returned a non-finite state.\r"
        return NaN
    endif

    Make/FREE/D/N=3 endpoint_derivative
    KopchaPopulationODE(coefficients, parameters[%simulationTimeS], finalState, endpoint_derivative)
    Variable residual = max(abs(endpoint_derivative[0]), abs(endpoint_derivative[1]))
    residual = max(residual, abs(endpoint_derivative[2]))
    return residual / parameters[%generationRateCm3S]
End


// Calculate current, photocurrent, residual, Voc, and phi_R for one model point.
// Args:
//     voltageV: Applied potential in volts.
//     deltaGRedV: Nonnegative favorable transfer magnitude in volts.
//     parameters: Labeled model parameter wave.
//     finalState: Three-point scratch/output population wave in cm^-3.
//     pointOutput: Five-point output [J, Jph, residual, Voc, phi_R].
// Returns:
//     Variable: One on success and zero on invalid output.
Function KopchaCalculatePoint(voltageV, deltaGRedV, parameters, finalState, pointOutput)
    Variable voltageV, deltaGRedV
    Wave parameters, finalState, pointOutput

    if (numpnts(pointOutput) != 5)
        printf "KopchaCalculatePoint error: pointOutput must contain five points.\r"
        return 0
    endif

    Variable residual = KopchaSolvePoint(voltageV, deltaGRedV, parameters, finalState)
    Variable kExBHJS = KopchaExtractionRateS(voltageV, 0, parameters)
    Variable kExETLS = KopchaExtractionRateS(voltageV, 1, parameters)
    Variable extractedVolumeRate = min(kExBHJS * finalState[0], kExETLS * finalState[2])
    Variable totalLengthCm = (parameters[%bhjThicknessNm] + parameters[%etlThicknessNm]) * 1e-7
    Variable extractedFluxCm2S = extractedVolumeRate * totalLengthCm
    Variable phiR = KopchaRadiativeEfficiency(deltaGRedV, parameters)
    Variable thermalVoltageV = KopchaThermalVoltageV(parameters)
    Variable darkGeneration = KopchaDarkGenerationRateCm3S(parameters)
    Variable radiativeLoss = darkGeneration * totalLengthCm / phiR
    radiativeLoss *= exp(voltageV / thermalVoltageV) - 1
    Variable photocurrentACm2 = (extractedFluxCm2S - radiativeLoss) * kKopchaElementaryChargeC
    Variable openCircuitVoltageV = thermalVoltageV
    openCircuitVoltageV *= ln(parameters[%generationRateCm3S] / darkGeneration * phiR + 1)
    Variable etlReductionV = KopchaETLReductionPotentialV(deltaGRedV, parameters)
    Variable overpotentialV = (parameters[%donorOxidationV] + etlReductionV) / 2
    overpotentialV -= parameters[%hydrogenReductionV] + openCircuitVoltageV
    overpotentialV += voltageV
    Variable logisticDenominator = 1 + exp(-parameters[%tafelInverseV] * overpotentialV)
    Variable currentACm2 = photocurrentACm2
    currentACm2 += (parameters[%exchangeCurrentACm2] - photocurrentACm2) / logisticDenominator

    pointOutput[0] = currentACm2
    pointOutput[1] = photocurrentACm2
    pointOutput[2] = residual
    pointOutput[3] = openCircuitVoltageV
    pointOutput[4] = phiR
    return numtype(sum(pointOutput)) == 0
End


// Run the complete 161-voltage by 21-offset Figure 1 calculation.
// Args:
//     plotResults: Optional nonzero value plots panels b-d after calculation.
// Returns:
//     Variable: One on success and zero when a point calculation fails.
Function KopchaRunFigure1([plotResults])
    Variable plotResults
    if (ParamIsDefault(plotResults))
        plotResults = 1
    endif

    Wave parameters = KopchaGetParameters()
    DFREF saveDF = GetDataFolderDFR()
    SetDataFolder $ksKopchaDataFolder

    Variable numVoltages = 161
    Variable numOffsets = 21
    Make/O/D/N=(numVoltages) voltage_v = p * 0.8 / (numVoltages - 1)
    Make/O/D/N=(numOffsets) delta_g_red_v = p * 0.4 / (numOffsets - 1)
    Make/O/D/N=(numVoltages, numOffsets) current_a_cm2 = 0
    Make/O/D/N=(numVoltages, numOffsets) photocurrent_a_cm2 = 0
    Make/O/D/N=(numOffsets) current_at_zero_a_cm2 = 0
    Make/O/D/N=(numOffsets) pce_percent = 0
    Make/O/D/N=(numOffsets) open_circuit_voltage_v = 0
    Make/O/D/N=(numOffsets) relative_rhs_residual = 0
    Make/O/D/N=3 final_state_cm3 = 0
    Make/O/D/N=5 point_output = 0

    Wave voltageWave = voltage_v
    Wave offsetWave = delta_g_red_v
    Wave currentMatrix = current_a_cm2
    Wave photocurrentMatrix = photocurrent_a_cm2
    Wave currentAtZero = current_at_zero_a_cm2
    Wave pce = pce_percent
    Wave openCircuitVoltage = open_circuit_voltage_v
    Wave residual = relative_rhs_residual
    Wave finalState = final_state_cm3
    Wave pointOutput = point_output

    Variable offsetIndex, voltageIndex, powerDensity, maxPower
    for (offsetIndex = 0; offsetIndex < numOffsets; offsetIndex += 1)
        maxPower = 0
        for (voltageIndex = 0; voltageIndex < numVoltages; voltageIndex += 1)
            if (!KopchaCalculatePoint(voltageWave[voltageIndex], offsetWave[offsetIndex], parameters, finalState, pointOutput))
                printf "KopchaRunFigure1 error at voltage index %d, offset index %d.\r", voltageIndex, offsetIndex
                SetDataFolder saveDF
                return 0
            endif
            currentMatrix[voltageIndex][offsetIndex] = pointOutput[0]
            photocurrentMatrix[voltageIndex][offsetIndex] = pointOutput[1]
            residual[offsetIndex] = max(residual[offsetIndex], pointOutput[2])
            openCircuitVoltage[offsetIndex] = pointOutput[3]
            powerDensity = pointOutput[0] * voltageWave[voltageIndex]
            maxPower = max(maxPower, powerDensity)
        endfor
        currentAtZero[offsetIndex] = currentMatrix[0][offsetIndex]
        pce[offsetIndex] = 100 * maxPower / parameters[%incidentPowerWCm2]
    endfor

    Duplicate/O currentMatrix, current_matrix_ma_cm2
    Wave currentMatrixMA = current_matrix_ma_cm2
    currentMatrixMA *= 1e3
    Duplicate/O currentAtZero, current_at_zero_ma_cm2
    Wave currentAtZeroMA = current_at_zero_ma_cm2
    currentAtZeroMA *= 1e3
    Make/O/D/N=(numVoltages) jv_zero_offset_ma_cm2 = currentMatrixMA[p][0]

    Note/K currentMatrix, "dimensions:voltage,offset;units:A cm^-2;BHJ:131 nm;ETL:98 nm"
    Note/K pce, "units:percent;definition:max(J*V)/0.1 W cm^-2"
    SetDataFolder saveDF

    if (plotResults)
        KopchaPlotFigure1()
    endif
    return 1
End


// Plot the zero-offset JV curve corresponding to Figure 1b.
// Args:
//     None.
// Returns:
//     Variable: One after creating or replacing the graph.
Function KopchaPlotFigure1B()
    Wave voltage = root:packages:KopchaPEC:voltage_v
    Wave currentMA = root:packages:KopchaPEC:jv_zero_offset_ma_cm2

    DoWindow/K KopchaFig1B
    Display/N=KopchaFig1B currentMA vs voltage
    ModifyGraph/W=KopchaFig1B tick=2, mirror=1, standoff=0, lsize=2
    Label/W=KopchaFig1B left "J (mA cm\\S-2\\M)"
    Label/W=KopchaFig1B bottom "Applied potential (V)"
    return 1
End


// Plot PCE and zero-bias current versus offset as in Figure 1c.
// Args:
//     None.
// Returns:
//     Variable: One after creating or replacing the graph.
Function KopchaPlotFigure1C()
    Wave offset = root:packages:KopchaPEC:delta_g_red_v
    Wave pce = root:packages:KopchaPEC:pce_percent
    Wave currentMA = root:packages:KopchaPEC:current_at_zero_ma_cm2

    DoWindow/K KopchaFig1C
    Display/N=KopchaFig1C pce vs offset
    AppendToGraph/R/W=KopchaFig1C currentMA vs offset
    ModifyGraph/W=KopchaFig1C tick=2, mirror=0, standoff=0, lsize=2
    ModifyGraph/W=KopchaFig1C rgb(current_at_zero_ma_cm2)=(65535, 0, 0)
    Label/W=KopchaFig1C left "PCE (%)"
    Label/W=KopchaFig1C right "J\\B V=0\\M (mA cm\\S-2\\M)"
    Label/W=KopchaFig1C bottom "|Delta G\\Bred\\M| (V)"
    return 1
End


// Plot the family of offset-dependent JV curves corresponding to Figure 1d.
// Args:
//     None.
// Returns:
//     Variable: One after creating or replacing the graph.
Function KopchaPlotFigure1D()
    Wave voltage = root:packages:KopchaPEC:voltage_v
    Wave currentMatrixMA = root:packages:KopchaPEC:current_matrix_ma_cm2
    Variable numOffsets = dimsize(currentMatrixMA, 1)
    Variable offsetIndex

    DoWindow/K KopchaFig1D
    Display/N=KopchaFig1D currentMatrixMA[][0] vs voltage
    for (offsetIndex = 1; offsetIndex < numOffsets; offsetIndex += 1)
        AppendToGraph/W=KopchaFig1D currentMatrixMA[][offsetIndex] vs voltage
    endfor
    ModifyGraph/W=KopchaFig1D tick=2, mirror=1, standoff=0, lsize=1.5
    Label/W=KopchaFig1D left "J (mA cm\\S-2\\M)"
    Label/W=KopchaFig1D bottom "Applied potential (V)"

    ColorTab2Wave Rainbow
    Wave colorTable = M_colors
    String traceNames = TraceNameList("KopchaFig1D", ";", 1)
    String traceName
    Variable colorIndex
    for (offsetIndex = 0; offsetIndex < numOffsets; offsetIndex += 1)
        traceName = StringFromList(offsetIndex, traceNames)
        colorIndex = round(offsetIndex * (dimsize(colorTable, 0) - 1) / (numOffsets - 1))
        ModifyGraph/W=KopchaFig1D rgb($traceName)=(colorTable[colorIndex][0], colorTable[colorIndex][1], colorTable[colorIndex][2])
    endfor
    KillWaves/Z M_colors
    return 1
End


// Plot all three reconstructed panels after a successful sweep.
// Args:
//     None.
// Returns:
//     Variable: One after all three graphs are created.
Function KopchaPlotFigure1()
    KopchaPlotFigure1B()
    KopchaPlotFigure1C()
    KopchaPlotFigure1D()
    return 1
End


// Verify the Igor sweep against numerical landmarks from the Python model.
// Args:
//     rerun: Optional nonzero value reruns the complete sweep before checking.
// Returns:
//     Variable: One when every landmark is within tolerance, otherwise zero.
Function KopchaVerifyPythonLandmarks([rerun])
    Variable rerun
    if (ParamIsDefault(rerun))
        rerun = 0
    endif

    Wave/Z currentAtZero = root:packages:KopchaPEC:current_at_zero_ma_cm2
    if (rerun || !WaveExists(currentAtZero))
        if (!KopchaRunFigure1(plotResults=0))
            return 0
        endif
        Wave currentAtZero = root:packages:KopchaPEC:current_at_zero_ma_cm2
    endif
    Wave pce = root:packages:KopchaPEC:pce_percent
    Wave residual = root:packages:KopchaPEC:relative_rhs_residual

    Variable currentPeak = -Inf
    Variable currentPeakIndex = -1
    Variable pcePeak = -Inf
    Variable pcePeakIndex = -1
    Variable maxResidual = 0
    Variable index
    for (index = 0; index < numpnts(currentAtZero); index += 1)
        if (currentAtZero[index] > currentPeak)
            currentPeak = currentAtZero[index]
            currentPeakIndex = index
        endif
        if (pce[index] > pcePeak)
            pcePeak = pce[index]
            pcePeakIndex = index
        endif
        maxResidual = max(maxResidual, residual[index])
    endfor

    Variable passed = 1
    passed = passed && abs(currentAtZero[0] - 6.62056266) < 0.08
    passed = passed && currentPeakIndex == 6
    passed = passed && abs(currentPeak - 10.72772566) < 0.12
    passed = passed && pcePeakIndex == 3
    passed = passed && abs(pcePeak - 1.64493843) < 0.03
    passed = passed && maxResidual < 0.005

    printf "Kopcha PEC verification: zero-offset J = %.6g mA cm^-2\r", currentAtZero[0]
    printf "Kopcha PEC verification: peak J = %.6g mA cm^-2 at index %d\r", currentPeak, currentPeakIndex
    printf "Kopcha PEC verification: peak PCE = %.6g %% at index %d\r", pcePeak, pcePeakIndex
    printf "Kopcha PEC verification: maximum residual = %.6g\r", maxResidual
    printf "Kopcha PEC verification: %s\r", SelectString(passed, "FAILED", "PASSED")
    return passed
End
