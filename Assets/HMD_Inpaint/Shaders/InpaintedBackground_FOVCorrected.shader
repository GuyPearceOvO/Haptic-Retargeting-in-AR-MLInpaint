Shader "Custom/InpaintedBackground_FOVCorrected"
{
    Properties
    {
        _MainTex ("Texture", 2D) = "white" {}
        _Color ("Color", Color) = (1,1,1,1)
        
        [Header(FOV Correction)]
        _SourceFOV ("Source FOV (Ultraleap)", Range(60, 180)) = 170
        _TargetFOV ("Target FOV (HMD)", Range(30, 120)) = 60
        _EnableFOVCorrection ("Enable FOV Correction", Float) = 1
        
        [Header(Fine Tuning)]
        _UVOffsetX ("UV Offset X", Range(-0.5, 0.5)) = 0
        _UVOffsetY ("UV Offset Y", Range(-0.5, 0.5)) = 0
        _UVScaleX ("UV Scale X", Range(0.1, 2.0)) = 1
        _UVScaleY ("UV Scale Y", Range(0.1, 2.0)) = 1
    }
    SubShader
    {
        // Render as background - earliest in render queue
        Tags { "RenderType"="Background" "Queue"="Background" }

        // Key settings to not block virtual objects:
        ZWrite Off          // Don't write to depth buffer
        ZTest Always        // Always pass depth test
        Cull Off            // Render both sides

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv : TEXCOORD0;
            };

            struct v2f
            {
                float2 uv : TEXCOORD0;
                float4 vertex : SV_POSITION;
            };

            sampler2D _MainTex;
            float4 _MainTex_ST;
            fixed4 _Color;
            
            float _SourceFOV;
            float _TargetFOV;
            float _EnableFOVCorrection;
            float _UVOffsetX;
            float _UVOffsetY;
            float _UVScaleX;
            float _UVScaleY;

            // FOV correction function
            // Maps UV from target FOV (HMD display) to source FOV (Ultraleap IR camera)
            float2 ApplyFOVCorrection(float2 uv)
            {
                // Convert UV from [0,1] to [-1,1] (centered)
                float2 centered = uv * 2.0 - 1.0;
                
                // Calculate half angles in radians
                float sourceHalfAngle = radians(_SourceFOV * 0.5);
                float targetHalfAngle = radians(_TargetFOV * 0.5);
                
                // The key insight:
                // - The Quad displays at targetFOV (60°)
                // - The texture was captured at sourceFOV (170°)
                // - We need to sample only the central portion of the texture
                //   that corresponds to the targetFOV
                
                // Calculate the ratio of tangents
                // This maps the edge of the target FOV to the corresponding position in source FOV
                float tanRatio = tan(targetHalfAngle) / tan(sourceHalfAngle);
                
                // Scale the centered UV by this ratio
                // This effectively "zooms in" on the center of the Ultraleap image
                float2 corrected = centered * tanRatio;
                
                // Convert back to [0,1] range
                return corrected * 0.5 + 0.5;
            }

            v2f vert (appdata v)
            {
                v2f o;
                o.vertex = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                return o;
            }

            fixed4 frag (v2f i) : SV_Target
            {
                float2 uv = i.uv;
                
                // Apply FOV correction if enabled
                if (_EnableFOVCorrection > 0.5)
                {
                    uv = ApplyFOVCorrection(uv);
                }
                
                // Apply manual fine-tuning adjustments
                uv = (uv - 0.5) * float2(_UVScaleX, _UVScaleY) + 0.5;
                uv += float2(_UVOffsetX, _UVOffsetY);
                
                // Clamp UV to valid range to avoid edge artifacts
                uv = saturate(uv);
                
                fixed4 col = tex2D(_MainTex, uv) * _Color;
                return col;
            }
            ENDCG
        }
    }
}
