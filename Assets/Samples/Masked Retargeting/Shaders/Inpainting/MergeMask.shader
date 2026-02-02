//
// HRTK: MergeMask.compute
//
// Copyright (c) 2023 Brandon Matthews
//

Shader "VSTAR/Merge"
{
    Properties
    {
        [HideInInspector] _MainTex ("Texture", 2D) = "white" {}
        [HideInInspector] _MaskTex ("Texture", 2D) = "white" {}
        _MaskColor ("Mask Color", Color) = (1,1,1,1)
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        LOD 100

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag

            #include "UnityCG.cginc"

            struct v2f
            {
                float4 vertex : SV_POSITION;
                float2 uv : TEXCOORD0;
            };

            v2f vert ( appdata_img v )
            {
                v2f o;
            
                o.vertex = UnityObjectToClipPos(v.vertex);
                o.uv = v.texcoord;
                return o;
            }

            sampler2D _MainTex;
            sampler2D _MaskTex;
            fixed4 _MaskColor;

            fixed4 frag (v2f i) : SV_Target
            {
                // Currently assuming same resolution and perfectly aligned
                // Get Texture Color
                fixed4 texCol = tex2D(_MainTex, i.uv);
                // Get Mask Color, white indicates "remove this area"
                fixed4 maskCol = tex2D(_MaskTex, i.uv);
                // Use the red channel (or any channel, they're all the same) as the mask
                // White (1.0) means remove, black (0.0) means keep
                float maskValue = maskCol.r;
                
                return texCol * (1.0 - maskValue);
            }
            ENDCG
        }
    }
}
