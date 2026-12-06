//
//  FFR.swift
//
// Foveation vars as negotiated with the Streamer.
//

import Foundation
import Metal

struct FoveationVars {
    let enabled: Bool
    
    let targetEyeWidth: UInt32
    let targetEyeHeight: UInt32
    let optimizedEyeWidth: UInt32
    let optimizedEyeHeight: UInt32

    let eyeWidthRatio: Float
    let eyeHeightRatio: Float

    let centerSizeX: Float
    let centerSizeY: Float
    let edgeRatioX: Float
    let edgeRatioY: Float
}

struct FFR {
    private init() {}
    
    // The Streamer aligns these to its encoder (ALVR v21), so they must be used as they are.
    public static func calculateFoveationVars(alvrEvent: StreamingStarted_Body) -> FoveationVars {
        guard alvrEvent.enable_foveated_encoding else {
            return FoveationVars(
                enabled: false,
                targetEyeWidth: 0,
                targetEyeHeight: 0,
                optimizedEyeWidth: 0,
                optimizedEyeHeight: 0,
                eyeWidthRatio: 0,
                eyeHeightRatio: 0,
                centerSizeX: 0,
                centerSizeY: 0,
                edgeRatioX: 0,
                edgeRatioY: 0
            )
        }

        let params = alvrEvent.foveated_encoding
        return FoveationVars(
            enabled: true,
            targetEyeWidth: alvrEvent.view_width,
            targetEyeHeight: alvrEvent.view_height,
            optimizedEyeWidth: params.encoded_view_resolution.0,
            optimizedEyeHeight: params.encoded_view_resolution.1,
            eyeWidthRatio: params.view_ratio.0,
            eyeHeightRatio: params.view_ratio.1,
            centerSizeX: params.center_size.0,
            centerSizeY: params.center_size.1,
            edgeRatioX: params.edge_ratio.0,
            edgeRatioY: params.edge_ratio.1
        )
    }

    // Left eye X/Y, then right eye X/Y. Used until the Streamer sends centers with the frames.
    public static func negotiatedCenterShifts(_ alvrEvent: StreamingStarted_Body) -> SIMD4<Float> {
        let shifts = alvrEvent.foveated_encoding.center_shifts
        return SIMD4<Float>(shifts.0.0, shifts.0.1, shifts.1.0, shifts.1.1)
    }
    
    public static func makeFunctionConstants(_ vars: FoveationVars) -> MTLFunctionConstantValues {
        let constants = MTLFunctionConstantValues()
        var boolValue = vars.enabled
        constants.setConstantValue(&boolValue, type: .bool, index: ALVRFunctionConstant.ffrEnabled.rawValue)
        
        var float2Value: [Float32] = [vars.eyeWidthRatio, vars.eyeHeightRatio]
        constants.setConstantValue(&float2Value, type: .float2, index: ALVRFunctionConstant.ffrCommonShaderEyeSizeRatio.rawValue)
        
        float2Value = [vars.centerSizeX, vars.centerSizeY]
        constants.setConstantValue(&float2Value, type: .float2, index: ALVRFunctionConstant.ffrCommonShaderCenterSize.rawValue)
        
        float2Value = [vars.edgeRatioX, vars.edgeRatioY]
        constants.setConstantValue(&float2Value, type: .float2, index: ALVRFunctionConstant.ffrCommonShaderEdgeRatio.rawValue)
        
        return constants
    }
}
